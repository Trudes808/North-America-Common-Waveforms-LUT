"""Wi-Fi from an address block of a maker of drones: what the address term of the bound counts (the audit of 2026-12-28, finding 11)."""
from __future__ import annotations

import math

import numpy as np

from nacw.core import registry
from nacw.core.types import Level
from nacw.core.uas import wifi_link as wl
from nacw.core.uas.tx import control_frame
from nacw.core.wifi import tx
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms._base import Case, add_noise, emission

WID = "drone_wifi_link"
A, B, OTHER = "60:60:1f:01:02:03", "60:60:1f:0a:0b:0c", "02:11:22:33:44:55"


def run(frames, seed=1):
    rng = np.random.default_rng(seed)
    x, _ = tx.scene([tx.nonht_ppdu(f, 24, int(rng.integers(1, 128))) for f in frames], rng)
    c = Case(add_noise(x, 20e6, 20e6, 25.0, rng), 20e6, 2437e6, 20e6)
    v = registry.verifier(WID).verify(emission(c))
    return v, ladder(0.5, v, registry.demodulator(WID).demod(emission(c), v))[0]


def test_frames_of_one_address_are_one_address():
    """Six frames to or from one station of the maker: the address is met once, whatever the number of frames; a second station of the maker is a second one."""
    one, _ = run([control_frame(11, OTHER, A)] * 6)
    n = one.measurements["headers_decoded"]
    assert n == 6 and one.measurements["frames"] == 6 and one.measurements["addresses"] == 1
    assert one.verified and abs(one.log10_pfa - math.log10(n * wl.P_HEADER)) < 1e-6
    two, _ = run([control_frame(11, OTHER, A)] * 3 + [control_frame(11, OTHER, B)] * 3)
    assert two.measurements["addresses"] == 2 and two.log10_pfa < 1.9 * one.log10_pfa
    alone, _ = run([control_frame(11, OTHER, A)])
    assert not alone.verified                                      # (two frames at least)


def test_it_says_what_is_shown():
    v, level = run([control_frame(11, OTHER, A)] * 4)
    assert level == Level.CONFIRMED
    assert "cameras" in registry.verifier(WID).name and "maker of drones" in registry.verifier(WID).name and "a camera" in v.evidence
    assert "60:60" not in str(v.measurements) + v.evidence and all(isinstance(e.group, int) for e in v.events)
