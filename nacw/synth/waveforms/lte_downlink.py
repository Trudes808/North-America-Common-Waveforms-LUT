"""Reference transmitter of the LTE synchronisation signals: PSS / SSS written into an OFDM grid.

lte_sync_overwrite() is the sym_fn of synth.modulators.ofdm that puts PSS and SSS into symbols 6 / 5 of subframes 0
and 5 (FDD, normal CP) (moved unchanged from decode_waveforms.py).
"""
from __future__ import annotations

import numpy as np

from ...stage3_demod.waveforms.lte_downlink import lte_pss_freq, lte_sss_freq


def lte_sync_overwrite(nid1: int, nid2: int, n_fft: int, scs_hz: float, cp_s: float):
    """For synth.modulators.ofdm(sym_fn=...): a function (symbol index -> {bin: value}) that writes PSS / SSS into
    symbols 6 / 5 of subframes 0 and 5 (FDD, normal CP: 14 symbols per 1 ms subframe, 140 per frame)."""
    pss = lte_pss_freq(nid2)
    sss = {0: lte_sss_freq(nid1, nid2, 0), 5: lte_sss_freq(nid1, nid2, 5)}
    k = np.concatenate([np.arange(-31, 0), np.arange(1, 32)]) % n_fft

    def fn(s: int) -> dict:
        r = s % 140
        if r % 70 == 6:
            return {int(kk): v for kk, v in zip(k, pss)}
        if r % 70 == 5:
            return {int(kk): v for kk, v in zip(k, sss[0 if r < 70 else 5])}
        return {}
    return fn
