"""LTE uplink: what the verifier claims and what it must not, the demodulator's ceiling, the paired-PCI hint.

  * a UE's PUSCH subframes verify with the right width, DM-RS group (PCI mod 30) and the LTE grid offset; group
    hopping (a different group per slot) and sequence hopping (v per slot) verify too;
  * the demodulator never passes (no check without the grant), reads the data constellation (D1), payload not
    attempted, encryption "not read";
  * not claimed: one DM-RS symbol per subframe (no pair), bursts whose every symbol carries the base sequence
    (PUCCH-like), SRS comb symbols alone, NR PUSCH frames (several seeds), noise with forced segments;
  * the paired downlink PCI (em.meta["dl_cells"]) is used and checked against the group;
  * the LTE-M helper lists the subframes;
  * file mode (em.meta["spans"], the track's own time): spans over the bursts verify, with events inside them and the
    bound of the search actually run (fewer pairs); spans over the noise between the bursts do not;
  * on air (data): the 700 MHz uplink look of 2026-11-10 holds LTE PUSCH bursts that verify.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from nacw.core.capture import CaptureIQ
from nacw.core.lte import uplink as U
from nacw.core.types import Emission, Payload
from nacw.stage2_verify.waveforms import lte_ul as s2
from nacw.stage2_verify.waveforms import nr_ul as nr_s2
from nacw.stage3_demod.waveforms import lte_ul as s3
from nacw.synth.waveforms import lte_ul as sy
from nacw.synth.waveforms import nr_ul as nr_sy
from nacw.synth.waveforms._base import Case, add_noise, emission

ORDERS = {2: "qpsk", 4: "16qam", 6: "64qam"}


def _seed(pred, start=0):
    for s in range(start, start + 400):
        t = sy.SYNTH.frames(np.random.default_rng(s))[1]
        if pred(t):
            return s
    raise AssertionError("no seed")


def _run(case, meta=None):
    em = emission(case)
    if meta:
        em.meta.update(meta)
    v = s2.VERIFIER.verify(em)
    return em, v


def test_pusch_verifies_with_its_group_width_and_grid():
    seed = _seed(lambda t: not t["group_hopping"] and not t["sequence_hopping"] and t["n_rb"] >= 4)
    case = sy.SYNTH.case(np.random.default_rng(seed), 20.0)
    em, v = _run(case)
    assert v.verified and v.log10_pfa < -10, v.evidence
    m = v.measurements
    assert m["dmrs_groups"] == [case.truth["pci"] % 30] and m["pci_mod_30"] == case.truth["pci"] % 30
    assert case.truth["n_rb"] in m["n_rb"]
    assert m["grid_class"].startswith("LTE") and m["subframes_detected"] >= 1
    a = m["allocations"][0]
    f_lo_true = case.fc_hz - 0.5 * case.truth["occupied_bw_hz"] + case.truth["f_off_hz"]
    assert abs(a["f_lo_hz"] - f_lo_true) < 15e3                                 # the allocation edge, within a subcarrier


def test_group_and_sequence_hopping_verify():
    for pred in (lambda t: t["group_hopping"] and t["n_rb"] >= 4, lambda t: t["sequence_hopping"] and t["n_rb"] >= 6):
        case = sy.SYNTH.case(np.random.default_rng(_seed(pred)), 20.0)
        em, v = _run(case)
        assert v.verified, v.evidence
        assert set(v.measurements["dmrs_groups"]) <= set(case.truth["u_set"])


def test_demodulator_never_confirms_and_reads_the_constellation():
    for order in (2, 4, 6):
        seed = _seed(lambda t: t["order"] == order and t["n_rb"] >= 6 and not t["group_hopping"])
        case = sy.SYNTH.case(np.random.default_rng(seed), 30.0)
        em, v = _run(case)
        d = s3.DEMODULATOR.demod(em, v)
        assert not d.ok and d.integrity_bits == 0 and d.payload == Payload.NOT_ATTEMPTED
        assert d.encryption.startswith("not read") and d.depth == "D1"
        assert d.fields["modulation"] == ORDERS[order], d.fields.get("evm")
        alone = s3.DEMODULATOR.demod(emission(case), None)
        assert not alone.ok and alone.fields.get("dmrs_groups") == d.fields.get("dmrs_groups")


def test_paired_downlink_pci_is_used_and_checked():
    seed = _seed(lambda t: not t["group_hopping"] and t["n_rb"] >= 3)
    case = sy.SYNTH.case(np.random.default_rng(seed), 15.0)
    pci = case.truth["pci"]
    em, v = _run(case, {"dl_cells": [{"rat": "lte", "pci": pci, "fc_hz": 737.5e6, "frame_start_s": 0.0, "scs_hz": 15e3,
                                      "duplex": "FDD"}]})
    assert v.verified and v.measurements["group_matches_paired_pci"]
    em2, v2 = _run(case, {"dl_cells": [{"rat": "lte", "pci": (pci + 1) % 504, "fc_hz": 737.5e6}]})
    assert v2.verified and not v2.measurements["group_matches_paired_pci"]


def _ue_signal(rng, n_rb, rb0, pci, symbols_fn, n_sf=4):
    """SC-FDMA subframes whose symbols are given by symbols_fn(l, M) -> (M,) values or None (TS 36.211 5.6)."""
    M = 12 * n_rb
    parts = []
    for _ in range(n_sf):
        G = np.zeros((14, 12 * sy.N_RB_UL), dtype=np.complex128)
        for l in range(14):
            a = symbols_fn(l, M)
            if a is not None:
                G[l, 12 * rb0: 12 * rb0 + M] = a
        parts.append(np.concatenate([sy.sc_fdma_symbol(G[l], sy.CP[0] if l % 7 == 0 else sy.CP[1]) for l in range(14)]))
        parts.append(np.zeros(len(parts[-1]), dtype=np.complex128))
    x = np.concatenate(parts) / math.sqrt(sy.NFFT)
    f_alloc = (12 * rb0 + 6 * n_rb - 6 * sy.N_RB_UL) * 15e3
    x = (x * np.exp(-2j * np.pi * f_alloc * np.arange(len(x)) / sy.FS)).astype(np.complex64)
    return Case(add_noise(np.concatenate([np.zeros(4000, np.complex64), x]), sy.FS, M * 15e3, 25.0, rng), sy.FS,
                sy.CARRIER_HZ + f_alloc, M * 15e3, {})


def _data(rng, M):
    return np.fft.fft(sy.qam(rng.integers(0, 2, 2 * M), 2)) / math.sqrt(M)


def test_not_claimed_one_dmrs_symbol_pucch_like_srs_only():
    rng = np.random.default_rng(5)
    u = 7
    one = _ue_signal(rng, 6, 4, 7, lambda l, M: sy.rbar(u, 0, M) if l == 3 else (None if l == 10 else _data(rng, M)))
    assert not _run(one)[1].verified
    pucch = _ue_signal(rng, 4, 4, 7, lambda l, M: sy.rbar(u, 0, M) * np.exp(2j * np.pi * rng.integers(0, 12) / 12 * np.arange(M)))
    v = _run(pucch)[1]
    assert not v.verified and v.measurements.get("pucch_like", 0) > 0, v.evidence

    def srs(l, M):
        if l != 13:
            return None
        a = np.zeros(M, dtype=np.complex128)
        a[0::2] = sy.rbar(u, 0, M // 2) * math.sqrt(2)
        return a
    srs_case = _ue_signal(rng, 8, 4, 7, srs, n_sf=8)
    assert not _run(srs_case)[1].verified
    em = emission(srs_case)
    assert not nr_s2.VERIFIER.verify(em).verified                              # an LTE SRS is not an NR DM-RS slot


def test_nr_pusch_frames_do_not_verify_lte():
    for k in range(12):
        case = nr_sy.SYNTH.case(np.random.default_rng(300 + k), 25.0)
        v = s2.VERIFIER.verify(emission(case))
        assert not v.verified, (case.truth["waveform"], case.truth["scs_hz"], v.evidence)


def test_noise_with_forced_segments_does_not_verify():
    """The activity gate rejects most pure noise; force the RS search over whole records of noise."""
    from nacw.core.lte import uplink_rx as rx
    worst = 0.0
    for k in range(20):
        rng = np.random.default_rng(900 + k)
        x = ((rng.standard_normal(int(0.02 * 7.68e6)) + 1j * rng.standard_normal(int(0.02 * 7.68e6))) / math.sqrt(2)).astype(np.complex64)
        seg = rx.Segments(np.array([0, 40000, 80000]), np.array([40000, 80000, 120000]), np.ones(3), 3, 1.0, np.zeros(3, int))
        fe = rx.front_end(x, 7.68e6, 2.7e6, 15e3, seg=seg)
        res = U.search_pusch(x, 7.68e6, 2.7e6, fe=fe)
        worst = min(worst, res.log10_pfa)
    assert worst > -3.0


def test_lte_m_helper_lists_the_subframes():
    seed = _seed(lambda t: not t["group_hopping"] and t["n_rb"] >= 4)
    case = sy.SYNTH.case(np.random.default_rng(seed), 20.0)
    out = U.pusch_transmissions(case.iq, case.fs, band_hz=s2.cut_bandwidth(case.bw_hz), fc_hz=case.fc_hz)
    dets = out[0]
    assert len(dets) >= len(case.truth["subframes"]) - 1
    assert all(d["u"] == case.truth["pci"] % 30 and d["n_rb"] == case.truth["n_rb"] for d in dets)
    t_true = np.array(case.truth["sf_times"]) + case.truth["t_off_s"]
    for d in dets:                                                              # subframe start, within a slot
        assert np.min(np.abs(t_true - d["t_subframe_s"])) < 0.6e-3


def _merged(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(float(a), float(b)) for a, b in out]


def _between(busy, dur, guard=0.5e-3):
    """The time between the bursts (guard on each side), pieces of at least 1 ms."""
    out, t = [], 0.0
    for a, b in busy:
        if a - guard - t > 1e-3:
            out.append((t, a - guard))
        t = max(t, b + guard)
    if dur - t > 1e-3:
        out.append((t, dur))
    return out


def test_file_mode_searches_the_tracks_own_spans():
    seed = _seed(lambda t: not t["group_hopping"] and t["n_rb"] >= 4)
    case = sy.SYNTH.case(np.random.default_rng(seed), 20.0)
    t_sf = np.array(case.truth["sf_times"]) + case.truth["t_off_s"]
    busy = _merged([(t - 50e-6, t + 1.05e-3) for t in t_sf])                    # the subframes, padded by a detector row
    whole = s2.VERIFIER.verify(emission(case))
    em = emission(case)
    em.meta["spans"] = busy
    own = s2.VERIFIER.verify(em)
    assert whole.verified and own.verified and own.log10_pfa < -10, own.evidence
    assert own.measurements["pci_mod_30"] == case.truth["pci"] % 30 and "own time" in own.evidence
    assert own.events and all(any(a - 1e-6 <= e.t0 and e.t1 <= b + 1e-6 for a, b in busy) for e in own.events)
    assert own.log10_pfa == s2.VERIFIER.bound_events(own.events, own.search)    # the penalty of the search run in the spans
    assert own.search["pairs"] < whole.search["pairs"]
    d = s3.DEMODULATOR.demod(em, own)
    assert not d.ok and d.events == [] and d.fields["log10_pfa"] == round(own.log10_pfa, 1)
    em = emission(case)
    em.meta["spans"] = _between(busy, len(case.iq) / case.fs)                    # the noise between the subframes
    quiet = s2.VERIFIER.verify(em)
    assert em.meta["spans"] and not quiet.verified and not quiet.events, quiet.evidence
    assert s2.VERIFIER.verify(emission(case)).log10_pfa == whole.log10_pfa      # no spans: the whole record, as before


SWEEP = Path("/srv/shared/Datasets/ARGUS/OOD_captures/lut_sweep_2026-11-10")
LOOK_700 = "n320_cell_700_ul_697-717MHz_c707M_r20M_g60_ch1"


@pytest.mark.data
def test_on_air_700_mhz_uplink_bursts_verify():
    p = SWEEP / LOOK_700 / f"{LOOK_700}.sigmf-data"
    if not p.exists():
        pytest.skip("sweep capture not found")
    cap = CaptureIQ(p, "ci16_le", 20e6, 707e6)
    em = Emission(source=cap, f_lo=711.648e6, f_hi=712.449e6)                    # a detector box of the look
    v = s2.VERIFIER.verify(em)
    assert v.verified and v.log10_pfa < -20, v.evidence
    assert v.measurements["grid_class"].startswith("LTE")
    assert not nr_s2.VERIFIER.verify(Emission(source=cap, f_lo=711.648e6, f_hi=712.449e6)).verified
