"""nbiot: NB-IoT downlink anchor carrier, all three stages (nacw/core/lte/nbiot.py, nacw/stage2_verify/waveforms/nbiot.py,
nacw/stage3_demod/waveforms/nbiot.py, nacw/synth/waveforms/nbiot.py).

Fast tests develop on NumPy; `-m gpu` compares the CuPy path with it; `-m data` reads the real 700 MHz looks (an anchor in
the guard band above the 746-756 MHz LTE carrier, PCI 319, two ports, guard-band mode).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.fec.gf2 import crc_value
from nacw.core.lte import nbiot as nb
from nacw.core.types import Emission, Level, Payload
from nacw.pipeline.confidence import ladder
from nacw.stage2_verify.base import VERIFY_MAX_LOG10_PFA
from nacw.stage2_verify.waveforms import nbiot as s2
from nacw.stage3_demod.waveforms import nbiot as s3
from nacw.synth.waveforms import nbiot as tx
from nacw.synth.waveforms._base import emission, noise_only


# ------------------------------------------------------------------------------------------ sequences and maps
def test_npbch_resource_map_has_100_elements_and_misses_the_reference_signals():
    for pci in range(6):
        res = nb.npbch_res(pci)
        assert len(res) == 100 and len(set(res.tolist())) == 100
        pos, _ = nb.nrs(pci)
        assert not set(res.tolist()) & set(pos.reshape(-1).tolist())
        assert all(p // 12 in (5, 6, 12, 13) for p in pos.reshape(-1))


def test_nsss_sequences_are_unit_modulus_and_nearly_orthogonal():
    B = nb.nsss_base()
    assert B.shape == (504, 132) and np.allclose(np.abs(B), 1.0)
    G = np.abs(B[:40] @ B[:40].conj().T) ** 2 / 132 ** 2
    off = G[~np.eye(40, dtype=bool)]
    assert off.max() < 0.12                       # a wrong PCI keeps at most ~1/9 of the energy


def test_npbch_coding_round_trip_through_the_receiver_decoder():
    """Encode a MIB-NB as the transmitter does (CRC mask, TBCC, rate matching, scrambling) and decode each 200-bit block
    with the receiver's de-rate-matching table and the batched tail-biting Viterbi: every block gives the MIB back."""
    from nacw.core.fec.lte_bch import TBCC_GENERATORS
    from nacw.core.fec.viterbi_batch import viterbi_batch
    rng = np.random.default_rng(1)
    pci = 319
    mib = rng.integers(0, 2, 34).astype(np.uint8)
    for ports in (1, 2):
        e = tx.npbch_bits(mib, ports, pci)
        soft = (1.0 - 2.0 * e).astype(np.float32).reshape(8, 200) * nb.npbch_scrambling(pci)   # descrambled
        coded = np.einsum("bj,bjc->bc", soft, nb._derate_table())
        bits, _, _ = viterbi_batch(np.concatenate([coded] * 3, axis=1), K=7, gens=TBCC_GENERATORS, start_zero=False)
        bits = bits[:, 50:100]
        crc = crc_value(bits[:, :34], 0x1021, 16).astype(np.int64)
        rx = np.array([int("".join(map(str, r)), 2) for r in bits[:, 34:]])
        assert (bits[:, :34] == mib).all() and ((crc ^ nb.CRC_MASK[ports]) == rx).all()


def test_mib_nb_fields():
    a = np.zeros(34, dtype=np.uint8)
    a[0:4] = (1, 1, 1, 1)                         # SFN MSBs 15
    a[16:18] = (1, 0)                             # guardband
    a[18:20] = (0, 1)                             # raster offset -2.5 kHz
    f = nb.parse_mib_nb(a)
    assert f["sfn_msb4"] == 15 and f["operation_mode"] == "guardband" and f["raster_offset_khz"] == -2.5


# ------------------------------------------------------------------------------------------ bound and negatives
def test_noise_does_not_verify_and_its_bounds_stay_near_zero():
    rng = np.random.default_rng(2)
    for fs in (3.84e6, 7.68e6):
        x = noise_only(int(0.3 * fs), rng)
        r = s2.VERIFIER.verify_iq(x, fs, 755e6)
        m = r.measurements
        assert not r.verified
        assert m["coherent_log10_pfa"] == 0.0 and m["nsss_log10_pfa"] == 0.0 and m["npss_log10_pfa"] > -2.0


def test_an_lte_carrier_without_an_anchor_does_not_verify():
    """The test transmitter of lte_downlink (5 / 10 MHz carriers, PSS / SSS / CRS / PBCH every frame): its frame-periodic
    content must not pass for an NPSS and an NSSS."""
    from nacw.synth.waveforms import lte_downlink as lte
    rng = np.random.default_rng(3)
    for _ in range(3):
        c = lte.SYNTH.case(rng, 20.0)
        r = s2.VERIFIER.verify(emission(c))
        assert not r.verified, r.evidence
        assert r.measurements.get("coherent_log10_pfa", 0.0) > VERIFY_MAX_LOG10_PFA


def test_coherent_bound_counts_the_whole_search():
    """bounds(): 120 log10(1 - c) + log10(G 140 NF) for the coherent fraction c, G the phase-rate grid."""
    row = np.zeros(15)
    row[[0, 1, 7, 9, 13, 14]] = [20.0, 20.0, 0.3, 0.0, 10, 20]
    b = s2.bounds(row, 256, 3.84e6)
    G = math.ceil(1.92e6 / nb.ROT_STEP_HZ)
    assert b["lp_coh"] == pytest.approx(120 * math.log10(0.7) + math.log10(G * 140 * 256))
    assert b["lp_npss"] == 0.0 and b["lp_nsss"] == 0.0


# ------------------------------------------------------------------------------------------ round trips
@pytest.mark.parametrize("seed,snr", [(7, 20.0), (8, 5.0), (9, 0.0), (10, -5.0)])
def test_round_trip_verifies_and_confirms(seed, snr):
    rng = np.random.default_rng(seed)
    c = tx.SYNTH.case(rng, snr)
    em = emission(c)
    v = s2.VERIFIER.verify(em)
    assert v.verified and v.measurements["pci"] == c.truth["pci"]
    d = s3.DEMODULATOR.demod(em, v)
    assert tx.SYNTH.check(c.truth, d), d.evidence
    assert d.fields["blocks_consistent"] and d.payload == Payload.CLEAR and d.integrity_bits >= 24
    lvl, _, _ = ladder(0.5, v, d)
    assert lvl == Level.CONFIRMED


def test_integrity_counts_sixteen_hypotheses_a_block():
    rng = np.random.default_rng(7)
    c = tx.SYNTH.case(rng, 20.0)
    em = emission(c)
    v = s2.VERIFIER.verify(em)
    d = s3.DEMODULATOR.demod(em, v)
    k, n = d.n_ok, d.search["blocks"]
    want = 16 * k - (math.lgamma(16 * n + 1) - math.lgamma(k + 1) - math.lgamma(16 * n - k + 1)) / math.log(2)
    assert d.integrity_bits == pytest.approx(want) and len(d.events) == k
    assert all(e.bits == 16.0 and e.identity == {"pci": c.truth["pci"]} for e in d.events)


# ------------------------------------------------------------------------------------------ one timing per alignment (phase 8N)
TIE_CASES = {"-6 dB": (77, (-6.0, 0.0, 10.0, -40.0, -6.0)), "+7 dB": (7070, (7.0,))}     # (seed, SNRs drawn: the last is used)


def _tie_case(name):
    seed, snrs = TIE_CASES[name]
    rng = np.random.default_rng(seed)
    return [tx.SYNTH.case(rng, snr) for snr in snrs][-1]


@pytest.mark.parametrize("nf", [128, 256, 1024])
def test_cp_starts_repeat_every_half_subframe(nf):
    """The structure behind the tie: offsets half a subframe apart have the same 14 CP starts, so symbol_timing offers
    one of them."""
    st, cp0, cp = nb.subframe_layout(nf)
    SF = 15 * nf
    cps = st - np.array([cp0 if l in (0, 7) else cp for l in range(14)])
    assert sorted((cps + SF // 2) % SF) == sorted(cps)


@pytest.mark.parametrize("name", TIE_CASES)
def test_timing_is_below_half_a_subframe_and_starts_within_the_first_frame(name):
    c = _tie_case(name)
    x, fs = _cut(c)
    h, st = nb.receive_batch(x[None, :], fs)
    o, _ = nb.symbol_timing(nb.resample_to(x[None, :], fs, st["fs_z"]), st["NF"], st["fs_z"])
    assert 0 <= int(o[0]) < st["SF"] // 2 and 0 <= h[0, 5] < 10 * st["SF"]
    want = (c.truth["t_off_s"] + 5e-3) % 10e-3                              # the transmitter's NPSS subframe
    assert abs(h[0, 5] / st["fs_z"] - want) < 3 / st["fs_z"]


def test_two_grids_of_one_alignment_give_one_start():
    """o and o + half a subframe name the same subframe start with slots 7 apart, also where the slot index wraps."""
    nf, fs_z, SF = 256, 3.84e6, 3840
    j = np.arange(140)
    for o in (0, 445, SF // 2 - 1):
        a = nb.subframe_start(np.full(140, o), j, nf, fs_z)
        b = nb.subframe_start(np.full(140, o + SF // 2), (j - 7) % 140, nf, fs_z)
        assert (a == b).all() and a.min() >= 0 and a.max() < 10 * SF


@pytest.mark.gpu
@pytest.mark.parametrize("name", TIE_CASES)
def test_tied_timing_gives_the_same_frames_on_both_engines(name):
    """The two cases of phase 8F2 beyond the device rule (log10 Pfa -7.61 / -7.24 and -98.2 / -90.5 host / device): the
    engines took timings half a subframe apart and analysed frames shifted by one."""
    import cupy as cp
    x, fs = _cut(_tie_case(name))
    a, b = s2.VERIFIER.verify_iq(x, fs, 755.5e6), s2.VERIFIER.verify_iq(cp.asarray(x), fs, 755.5e6)
    assert a.verified and b.verified and a.handoff["window_s"] == b.handoff["window_s"]
    assert a.measurements["pci"] == b.measurements["pci"] and a.measurements["frames"] == b.measurements["frames"]
    assert a.measurements["symbol_phase_rate_hz"] == b.measurements["symbol_phase_rate_hz"]
    assert abs(a.log10_pfa - b.log10_pfa) < 1e-3


# ------------------------------------------------------------------------------------------ batch and device paths
def _cut(c):
    em = emission(c)
    x, fs, _ = em.extract_cached(em.fc, s2.cut_width(em), 1.0)
    return np.asarray(x), fs


def _summary(v, d):
    return (bool(v.verified), v.measurements.get("pci"), len(v.events or []), bool(d.ok), round(float(d.integrity_bits), 3),
            len(d.events or []), d.fields.get("ports"), d.fields.get("operation_mode"))


def test_batch_of_rows_equals_one_row_at_a_time():
    rng = np.random.default_rng(11)
    cuts = [_cut(tx.SYNTH.case(rng, snr)) for snr in (20.0, 5.0, -5.0)]
    fs = cuts[0][1]
    n = min(len(x) for x, _ in cuts)
    X = np.stack([x[:n] for x, _ in cuts])
    vb = s2.VERIFIER.verify_batch(X, fs, [755.5e6] * 3)
    db = s3.DEMODULATOR.demod_batch(X, fs, [755.5e6] * 3, vers=vb)
    for i in range(3):
        v1 = s2.VERIFIER.verify_iq(X[i], fs, 755.5e6)
        d1 = s3.DEMODULATOR.demod_iq(X[i], fs, 755.5e6, v1)
        assert _summary(vb[i], db[i]) == _summary(v1, d1)
        assert vb[i].log10_pfa == pytest.approx(v1.log10_pfa, rel=1e-6)


def _device_agrees(cases):
    """(largest |dlog10 Pfa|, flips) of the CuPy path against the NumPy path on (x, fs, fc) cases."""
    import cupy as cp
    from nacw.core.backend import free_pools
    worst, flips = 0.0, []
    for x, fs, fc in cases:
        out = []
        for arr in (np.asarray(x), cp.asarray(x)):
            v = s2.VERIFIER.verify_iq(arr, fs, fc)
            out.append((v, s3.DEMODULATOR.demod_iq(arr, fs, fc, v)))
        (vn, dn), (vg, dg) = out
        worst = max(worst, abs((vn.log10_pfa or 0.0) - (vg.log10_pfa or 0.0)))
        if _summary(vn, dn) != _summary(vg, dg):
            flips.append((_summary(vn, dn), _summary(vg, dg)))
        free_pools()
    return worst, flips


@pytest.mark.gpu
def test_device_path_equals_numpy_on_test_frames():
    rng = np.random.default_rng(12)
    cases = []
    for snr in (20.0, 0.0, -5.0):
        for _ in range(2):
            x, fs = _cut(tx.SYNTH.case(rng, snr))
            cases.append((x, fs, 755.5e6))
    worst, flips = _device_agrees(cases)
    assert not flips and worst < 0.05


# ------------------------------------------------------------------------------------------ real captures (`-m data`)
LOOKS = ("OTA/n320_cell700_downlink_726-758MHz_c742M_r31p25M_g40_ch1",
         "lut_sweep_2026-11-10/n320_cell_700_dl_728-768MHz_c748M_r40M_g40_ch1",
         "lut_sweep_2026-11-10/n320_cell_700_dl_b12_b13_726.375-757.625MHz_c742M_r31p25M_g40_ch1")


def _capture(rel: str):
    import json
    from pathlib import Path

    from nacw.core.capture import CaptureIQ
    from tests._helpers import ood_roots
    for root in ood_roots():
        d = Path(root) / rel
        if d.is_dir():
            meta = json.load(open(next(d.glob("*.sigmf-meta"))))
            g = meta["global"]
            return CaptureIQ(next(d.glob("*.sigmf-data")), g["core:datatype"], g["core:sample_rate"],
                             meta["captures"][0]["core:frequency"])
    pytest.skip(f"{rel} not found")


@pytest.mark.data
@pytest.mark.parametrize("rel", LOOKS)
def test_real_guard_band_anchor_confirms(rel):
    """The LTE carrier box 746-756 MHz: the anchor at 755.597 MHz verifies (PCI 319) and its MIB-NB passes the CRC-16
    in every whole NPBCH block of the second (2 ports, guard-band mode, raster offset -2.5 kHz)."""
    em = Emission(source=_capture(rel), f_lo=746.0e6, f_hi=756.0e6)
    v = s2.VERIFIER.verify(em)
    assert v.verified and v.measurements["pci"] == 319
    assert abs(v.measurements["anchor_centre_hz"] - 755.5975e6) < 5e3
    d = s3.DEMODULATOR.demod(em, v)
    f = d.fields
    assert d.ok and f["ports"] == 2 and f["operation_mode"] == "guardband" and f["raster_offset_khz"] == -2.5
    assert f["blocks_consistent"] and d.n_ok == f["npbch_blocks"] >= 10 and d.integrity_bits > 100


@pytest.mark.data
def test_real_lte_carriers_without_an_anchor_do_not_verify():
    cap = _capture(LOOKS[0])
    for lo, hi in ((734.0e6, 744.0e6), (729.0e6, 734.0e6)):
        v = s2.VERIFIER.verify(Emission(source=cap, f_lo=lo, f_hi=hi))
        assert not v.verified, v.evidence


@pytest.mark.gpu
@pytest.mark.data
def test_device_path_equals_numpy_on_the_real_anchor():
    cases = []
    for rel in LOOKS:
        em = Emission(source=_capture(rel), f_lo=746.0e6, f_hi=756.0e6)
        x, fs, _ = em.extract_cached(em.fc, s2.cut_width(em), 1.0)
        cases.append((np.asarray(x), fs, em.fc))
    worst, flips = _device_agrees(cases)
    assert not flips and worst < 0.05


@pytest.mark.data
def test_real_x410_look_another_cell_confirms():
    """X410 2026-11-16, 654-1146 MHz at 491.52 MSps (whole second, another site): the same guard-band position (755.598
    MHz) holds another cell, PCI 272: verified, and 11 of 11 NPBCH blocks pass (2 ports, guard-band, -2.5 kHz)."""
    from tests.test_wf_lora_us915 import _capture as capture_whole
    cap = capture_whole("x410_491_2026-11-16/x410_cell_700_dl_654.24-1145.76MHz_c900M_r491p52M_g40_ch0", whole=True)
    em = Emission(source=cap, f_lo=746.0e6, f_hi=756.0e6)
    v = s2.VERIFIER.verify(em)
    assert v.verified and v.measurements["pci"] == 272
    d = s3.DEMODULATOR.demod(em, v)
    assert d.ok and d.fields["ports"] == 2 and d.fields["operation_mode"] == "guardband" and d.n_ok >= 10
    assert d.integrity_bits > 100
