"""Phase 17V: the bounds that hold against signals that are neither noise nor the waveform, each checked against trials of the alternative it
is written for, and the rules of the standards the verifiers rest on. (The whole verifiers against such signals: tests/test_negative_sets.py.)"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core.ble import le_phy
from nacw.core.lte import uplink_rx as rx
from nacw.stage2_verify.waveforms import bluetooth_le_data, dmr, fm_broadcast, hd_radio_fm, lora_us915, p25_phase1


@pytest.mark.parametrize("two", (False, True))
@pytest.mark.parametrize("n1,n2", ((96, 24), (40, 40), (240, 12)))
def test_ratio_tail_bounds_the_trials(two, n1, n2):
    """P(ln m1 / m2 >= t) of means of exponentials of one mean (two: of ratios with one true ratio) is below the bound at every t."""
    rng, n = np.random.default_rng(n1 + n2 + two), 200_000
    g = lambda k: rng.standard_gamma(k, n) / k  # noqa: E731
    x = np.log(g(n1) / g(n2)) if not two else np.log(g(n1) / g(n1)) - np.log(g(n2) / g(n2))
    for t in (0.2, 0.5, 0.8, 1.1):
        p, b = float((x >= t).mean()), 10 ** rx.log10_ratio_tail(t, n1, n2, two)
        assert p <= b * (1 + 4 / math.sqrt(max(p * n, 1))) and (p < 1e-4 or b < 60 * p), (t, p, b)
    assert rx.log10_ratio_tail(0.0, n1, n2) == 0.0 and rx.log10_ratio_tail(-1.0, n1, n2) == 0.0


def test_coherence_tail_bounds_the_trials():
    """|sum of n phasors of independent phases| >= rho n, for equal and unequal energies."""
    rng = np.random.default_rng(3)
    for e in (np.ones(14), np.r_[np.ones(7), 0.3 * np.ones(7)]):
        s = np.abs((e * np.exp(2j * np.pi * rng.uniform(size=(400_000, 14)))).sum(axis=1)) / e.sum()
        for rho in (0.3, 0.5, 0.7):
            p, b = float((s >= rho).mean()), 10 ** rx.log10_coherence_tail(e, rho * e.sum())
            assert p <= b and (p < 1e-4 or b < 40 * p), (rho, p, b)
    assert rx.log10_coherence_tail(np.ones(14), 14.0) < -12 and rx.log10_coherence_tail(np.ones(14), 0.0) == 0.0


def test_sign_flip_tail_bounds_the_trials():
    rng = np.random.default_rng(4)
    s = np.abs(rng.normal(0, 1, 57)) * 3
    t = (np.sign(rng.uniform(-1, 1, (300_000, 57))) * s).sum(axis=1)
    for k in (1.0, 2.0, 3.0):
        c = k * math.sqrt(float((s ** 2).sum()))
        keep = s.copy()                                                 # signs flipped until the sum is c: the bound sees |s| and the sum only
        i = np.argsort(s)
        for j in i:
            if keep.sum() - 2 * keep[j] >= c:
                keep[j] = -keep[j]
        c = float(keep.sum())
        p, b = float((t >= c).mean()), 10 ** hd_radio_fm.log10_sign_flip_tail(keep)
        assert p <= b and b < 60 * max(p, 1e-5), (k, p, b)
    assert hd_radio_fm.log10_sign_flip_tail(-s) == 0.0


@pytest.mark.parametrize("aa,ok", (
    (0x8E89BED6, False),                    # the advertising access address
    (0x8E89BED6 ^ (1 << 12), False),        # one bit from it
    (0x8E89BED6 ^ (3 << 12), True),
    (0x12345678, True),
    (0x5B5B5B5B, False),                    # four equal octets
    (0x1234FE78, False),                    # seven consecutive ones
    (0x00345678, False),                    # ten consecutive zeros (and no transition at the top)
    (0x55555AAA, False),                    # more than 24 transitions
    (0xF8345678, False),                    # one transition in the most significant six bits
))
def test_access_addresses_a_link_may_have(aa, ok):
    """Core Specification Vol 6 Part B 2.1.2."""
    assert le_phy.link_aa_allowed(aa) is ok


def _packet(aa, init, pdu, dev=250e3):
    return le_phy.LePacket(sample=0, phase=0, sym=0, aa=aa, pre_err=0, length=len(pdu), crc_init=init, dev_hz=dev, extra={"pdu": pdu})


def test_an_advertising_packet_with_a_misread_address_is_no_link():
    s2 = bluetooth_le_data
    far = 0x8E89BED6 ^ 0x00103040                                        # four bits wrong: an address a link may have, but the advertising CRCInit
    bad = [_packet(far, le_phy.ADV_CRC_INIT, bytes([i])) for i in range(3)]
    good = [_packet(far, 0x123456, bytes([i])) for i in range(3)]
    assert le_phy.link_aa_allowed(far) and s2.good_packets(bad, 1e6) == [] and s2.good_packets(bad, 2e6) == [] and s2.good_packets(good, 1e6) == good


def test_outer_fraction_of_the_payload():
    """Four levels: 1/2, the sync worth its 48 bits; one level: 1, the sync worth its 24 sign bits."""
    for s2 in (dmr, p25_phase1):
        assert s2.payload_outer([{"n_pay": 24, "n_out": 13}] * 4) == 0.5
        assert s2.payload_outer([{"n_pay": 24, "n_out": 24}] * 4) > 0.94
        assert s2.payload_outer([{"n_pay": 4, "n_out": 1}]) == 1.0          # nothing to go by
    assert dmr.sync_log10_p(0.5) == pytest.approx(dmr.log10_pattern_p(48, 5))
    assert dmr.sync_log10_p(1.0) == pytest.approx(dmr.log10_pattern_p(24, 5))


def test_dmr_syncs_must_share_a_slot_grid():
    hit = lambda s, f="BS": {"sample": s, "family": f}  # noqa: E731
    ev = lambda hs: [type("E", (), {"stats": h})() for h in hs]  # noqa: E731
    size = {"n": 20000, "n_samples": 30000}
    grid = [hit(1440 * i) for i in range(4)]
    stray = [hit(1440 * i + 200 + 97 * i) for i in range(5)]
    assert dmr.bound_of(ev(grid), size) < -15 and dmr.bound_of(ev(grid + stray[:2]), size) < -15
    assert dmr.bound_of(ev(grid[:2] + stray), size) == 0.0


def test_the_pilot_against_47_cfr_73():
    pl = lambda **k: {"freq": 19000.2, "ratio": 5000.0, "other": 9.0, "amp": 0.09 * 75e3, **k}  # noqa: E731
    f = fm_broadcast.line_log10_p
    lp, why = f(pl(), 500.0, 0.9, 0.6)
    assert why == "" and -6.5 < lp <= -5.0
    lp, why = f(pl(ratio=30.0, amp=0.03 * 75e3), 6e3, 0.9, 0.6)           # a weak station: less can be measured, less is claimed
    assert why == "" and -5.0 < lp <= -4.0
    for bad, off, steady in ((pl(freq=19004.2), 0.0, 0.9), (pl(other=6000.0), 0.0, 0.9), (pl(amp=0.02 * 75e3), 0.0, 0.9), (pl(), 60e3, 0.9), (pl(), 0.0, 0.01)):
        assert f(bad, off, steady, 0.6)[0] == 0.0 and f(bad, off, steady, 0.6)[1]


def test_an_unframed_lora_run_needs_random_steps():
    p = {"n": 20, "frame": {}, "rep_share": 0.0}
    assert lora_us915.lora_structured(dict(p, steps_alike=0.3)) and not lora_us915.lora_structured(dict(p, steps_alike=0.9))
    assert lora_us915.lora_structured(dict(p, steps_alike=0.9, frame={"sfd": True}))
