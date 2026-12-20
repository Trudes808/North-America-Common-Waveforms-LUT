"""Helpers of the Wi-Fi per-id tests: a band of PPDUs at 20 MSps as a stage input."""
from __future__ import annotations

import numpy as np

from nacw.core.wifi import ofdm_verify, tx
from nacw.synth.waveforms._base import Case, add_noise, emission


def case_of(ppdus, fc_hz: float, snr_db: float = 25.0, seed: int = 0) -> Case:
    rng = np.random.default_rng(seed)
    x, _ = tx.scene(ppdus, rng)
    p_on = float(np.mean(np.abs(np.concatenate(ppdus)) ** 2))
    return Case(add_noise(x, 20e6, 20e6, snr_db, rng, p_on), 20e6, fc_hz, 20e6, {}, snr_db)


def stages(wid: str, case: Case):
    from nacw.core import registry
    ofdm_verify.clear_cache()
    em = emission(case)
    v = registry.verifier(wid).verify(em)
    d = registry.demodulator(wid).demod(em, v) if v.verified else None
    return v, d
