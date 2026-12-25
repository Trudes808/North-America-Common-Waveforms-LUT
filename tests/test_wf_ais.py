"""AIS: lengths by message type, the training's tone in voiced audio, the slot grid, stations by class and no identity."""
from __future__ import annotations

import numpy as np

from nacw.core import registry
from nacw.stage2_verify.waveforms import ais as s2
from nacw.synth.waveforms import ais as tx
from nacw.synth.waveforms._base import emission

from tests._stages import foreign_case

V, D = registry.verifier("ais"), registry.demodulator("ais")


def test_every_type_and_length():
    for k, n in tx.LENGTHS.items():
        assert n // 8 in s2.OCTETS[k]
    got = {}
    for seed in range(20):
        c = tx.SYNTH.case(np.random.default_rng(seed), 20.0)
        d = D.demod(emission(c), V.verify(emission(c)))
        assert d.ok and tx.SYNTH.check(c.truth, d) and d.n_ok == len(c.truth["kinds"])
        for k in c.truth["kinds"]:
            got[tx.STATIONS[k]] = got.get(tx.STATIONS[k], 0) + 1
        assert sum(d.fields["stations"].values()) == d.n_ok and set(d.fields["stations"]) == {tx.STATIONS[k] for k in c.truth["kinds"]}
        assert set(d.fields) <= {*D.open_fields, "fc_hz"}
    assert set(got) == set(tx.STATIONS.values())


def test_voiced_audio_makes_the_training_but_never_a_burst():
    """FM voice has stretches at 2400 Hz that look like training and flag (6 in one record): reported at most, never evidence."""
    for src in ("lmr_analog_nbfm", "noaa_weather_radio"):
        for seed in range(25):
            v = V.verify(emission(foreign_case("ais", src, np.random.default_rng(seed), 25.0)))
            assert not v.verified and (v.log10_pfa is None or v.log10_pfa > -2), v.evidence


def test_the_bound():
    """A word of 31 random bits within e errors, a flag where one of the type's lengths ends."""
    rng = np.random.default_rng(1)
    w = (rng.random((3_000_000, 31)) < 0.5).sum(axis=1)
    assert (w <= 5).mean() < 1.2 * 10 ** (s2.log10_ball(31, 5) - 31 * s2.LOG10_2)
    assert s2.length_log10_p(1, 21) == -8 * s2.LOG10_2 and s2.length_log10_p(1, 22) == 0.0 and s2.length_log10_p(40, 21) == 0.0


def test_slot_grid_is_measured():
    c = tx.SYNTH.case(np.random.default_rng(0), 25.0)
    m = V.verify(emission(c)).measurements
    assert m["on_slot_grid"] == m["of_a_type_s_length"] == len(c.truth["kinds"]) and 1500 < m["deviation_hz"] < 2400
