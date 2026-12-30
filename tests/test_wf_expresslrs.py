"""ExpressLRS (900 MHz, 2.4 GHz): LoRa packets at an air rate's interval are a best guess. Another LoRa link keeps such intervals by chance (the audit of 2026-12-28, finding 4: 3 of 300 recordings had verified) or by its own design."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.types import Level
from nacw.core.uas import elrs
from nacw.core.uas.tx import chirp
from nacw.pipeline.confidence import ladder
from nacw.synth.waveforms._base import Case, add_noise, emission

OS = 4


def packet(rng, sf: int, n: int = 13) -> np.ndarray:
    down = chirp(sf, 0, OS, True)
    return np.concatenate([chirp(sf, 0, OS)] * 8 + [chirp(sf, 8 * v, OS) for v in (1, 2)] + [down, down, down[: len(down) // 4]] + [chirp(sf, int(rng.integers(1 << sf)), OS) for _ in range(n)])


def link(wid: str, sf: int, rng, step_s: float | None = None) -> Case:
    """Eight short packets of a private LoRa link: with pauses of random length (exponential, a packet in the mean), or one every step_s."""
    bw = elrs.BANDS["900" if wid.endswith("900") else "2g4"]["bw"]
    fs, parts = OS * bw, [np.zeros(int(1e-3 * OS * bw))]
    for _ in range(8):
        p = packet(rng, sf)
        parts += [p, np.zeros(int(rng.exponential(len(p))) if step_s is None else int(step_s * fs) - len(p))]
    x = np.concatenate(parts + [np.zeros(int(2e-3 * fs))])
    return Case(add_noise(x.astype(np.complex64), fs, bw, 20.0, rng), fs, registry.synth(wid).fc_hz, bw)


def judged(wid: str, c: Case):
    v = registry.verifier(wid).verify(emission(c))
    d = registry.demodulator(wid).demod(emission(c), v)
    return v, d, ladder(0.5, v, d)[0]


@pytest.mark.parametrize("part", [pytest.param(k, marks=[] if k == 1 else [pytest.mark.slow]) for k in range(6)])
def test_no_private_link_verifies(part):
    """The audit's 300 recordings (its seeds, SF7 at 500 kHz), in six parts; the quick set takes the second (seed 98 had verified at 10^-8104)."""
    for k in range(50 * part, 50 * part + 50):
        v, _, level = judged("expresslrs_900", link("expresslrs_900", 7, np.random.default_rng(k)))
        assert v.attempted and not v.verified and level == Level.CANDIDATE, (k, v.evidence)


@pytest.mark.parametrize("wid,sf,step", [("expresslrs_900", 7, 10e-3), ("expresslrs_2g4", 7, 10e-3)])
def test_a_link_that_keeps_such_an_interval_is_a_guess_and_the_packets_are_lora(wid, sf, step):
    """The case no bound can exclude: the interval is measured, reported and proves nothing; at 900 MHz the packets verify as LoRa."""
    c = link(wid, sf, np.random.default_rng(1), step)
    v, d, level = judged(wid, c)
    assert v.measurements["air_rate_hz"] == 100 and v.measurements["packets"] >= 3 and v.measurements["supports"]["name"] == "packet interval" and v.events
    assert not v.verified and v.log10_pfa in (None, 0.0) and level == Level.CANDIDATE and not d.variant and "no proof" in v.evidence
    if wid == "expresslrs_900":
        assert registry.verifier("lora_us915").verify(emission(c)).verified


def test_its_own_packets_are_a_guess_too():
    for wid in ("expresslrs_900", "expresslrs_2g4"):
        sy = registry.synth(wid)
        for k in range(4):
            c = sy.case(np.random.default_rng(k), 20.0)
            v, d, level = judged(wid, c)
            assert level == Level.CANDIDATE and sy.check(c.truth, d), v.evidence
