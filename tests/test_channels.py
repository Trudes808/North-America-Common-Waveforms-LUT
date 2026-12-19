"""core.channels.centres_for reproduces decode_waveforms.centre_for of f60ea81 for every demodulator's rule.

The old function is kept below verbatim (with the registry's centre strings) as the reference; the old "lte" rule is
"grid:100e3" now. Boxes are drawn around each rule's channels and far from them, at the usual capture rates.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.channels import centres_for

# decode_waveforms.REGISTRY[protocol]["centre"] at f60ea81, by stage-3 id
OLD_RULES = {"mode_s_adsb_1090": "fixed:1090e6", "fm_broadcast": "raster:200e3:87.9e6", "bluetooth_le": "set:2402e6,2426e6,2480e6:1.3e6",
             "lte_downlink": "lte", "pocsag": "box", "flex": "box", "itron_ert": "box", "p25_phase1": "box", "dmr": "box",
             "dect": "set:1921.536e6,1923.264e6,1924.992e6,1926.72e6,1928.448e6:0.9e6", "ieee802154_oqpsk": "raster:5e6:2405e6:1.6e6",
             "uat_978": "fixed:978e6"}
RATES = [5e6, 10e6, 12.5e6, 20e6, 20.48e6, 24.576e6, 25e6, 31.25e6, 50e6, 61.44e6, 100e6, 245.76e6, 491.52e6]


def old_centre_for(rule: str, fc_box: float, bw_box: float, rate: float) -> list[float]:
    """decode_waveforms.centre_for at f60ea81, with the rule passed in instead of looked up by protocol."""
    if rule.startswith("fixed:"):
        f = float(rule.split(":")[1])
        return [f] if abs(f - fc_box) <= max(0.6 * bw_box, 1.5e6) else []
    if rule.startswith("raster:"):
        parts = rule.split(":")
        sp, off = float(parts[1]), float(parts[2])
        tol = float(parts[3]) if len(parts) > 3 else 0.5 * sp
        f = off + round((fc_box - off) / sp) * sp
        return [f] if abs(f - fc_box) <= tol else []
    if rule.startswith("set:"):
        parts = rule.split(":")
        chans = [float(x) for x in parts[1].split(",")]
        tol = float(parts[2])
        f = min(chans, key=lambda c: abs(c - fc_box))
        return [f] if abs(f - fc_box) <= tol else []
    if rule == "lte":
        # 100 kHz raster around the box centre, widened by the detector's frequency resolution
        bin_hz = rate / 1024
        span = 2 * bin_hz + 60e3
        base = round(fc_box / 100e3) * 100e3
        k = int(math.ceil(span / 100e3))
        return [base + 100e3 * i for i in range(-k, k + 1)]
    return [fc_box]


def anchors(rule: str) -> list[float]:
    if rule.startswith("fixed:"):
        return [float(rule.split(":")[1])]
    if rule.startswith("set:"):
        return [float(x) for x in rule.split(":")[1].split(",")]
    if rule.startswith("raster:"):
        _, sp, off = rule.split(":")[:3]
        return [float(off) + k * float(sp) for k in range(-3, 12)]
    return [98.1e6, 739.0e6, 751.3e6, 931.9625e6, 1950.05e6, 2132.5e6]


def test_rules_are_the_registry_rules():
    for wid, old in OLD_RULES.items():
        rule = registry.demodulator(wid).centre_rule
        assert rule == ("grid:100e3" if old == "lte" else old), wid


@pytest.mark.parametrize("wid", sorted(OLD_RULES))
def test_centres_for_equals_old_centre_for(wid):
    rng = np.random.default_rng(7)
    old_rule, new_rule = OLD_RULES[wid], registry.demodulator(wid).centre_rule
    n = 0
    for f0 in anchors(old_rule):
        for _ in range(60):
            fc = f0 + float(rng.choice([0.0, 1.0])) * float(rng.uniform(-3e6, 3e6)) + float(rng.normal(0.0, 30e3))
            bw = float(rng.choice([12.5e3, 25e3, 200e3, 1.2e6, 2e6, 9e6, float(rng.uniform(1e3, 20e6))]))
            rate = float(rng.choice(RATES))
            assert centres_for(new_rule, fc, bw, rate) == old_centre_for(old_rule, fc, bw, rate), (wid, fc, bw, rate)
            n += 1
    assert n >= 60


def test_grid_rule_at_exact_raster_boundaries():
    # span / spacing is an integer at 20.48 MSps (2 bins = 40 kHz, + 60 kHz = 100 kHz): the ceil must agree
    for rate in (20.48e6, 71.68e6, 122.88e6):
        for fc in (739.0e6, 739.05e6, 739.0e6 + 1e-3):
            assert centres_for("grid:100e3", fc, 1e6, rate) == old_centre_for("lte", fc, 1e6, rate)
