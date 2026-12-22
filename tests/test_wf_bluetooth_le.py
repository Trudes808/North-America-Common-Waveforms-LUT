"""bluetooth_le: verification is monotonic in SNR (the burst finder's hole at 7-9 dB), and the hysteresis segmenter.

Before the fix (single 8 dB burst line) the verified fraction on the stage tests' frames, 20 cases per step, was
3 / 13 / 19 / 20 / 15 / 3 / 16 / 20 / 20 / 20 from 3 to 12 dB: packets whose smoothed power sat just under the line
were cut into fragments shorter than the 40-bit sync word. With hysteresis (8 / 4 dB, nacw/core/ble/adv_phy.py) it is
3 / 13 / 19 / 20 / 20 / 20 / 20 / 20 / 20 / 20, and confirmation at 10 dB rose from 7 to 16 of 20.
"""
from __future__ import annotations

import zlib

import numpy as np
import pytest

from nacw.core import registry
from nacw.core.dsp.hysteresis import find_segments_hysteresis
from nacw.core.types import Level
from tests._stages import run_stages

SNRS = tuple(float(s) for s in range(3, 13))
TRIALS = 20


def _verified_fraction(snr: float) -> tuple[float, float]:
    sy = registry.synth("bluetooth_le")
    nv = nc = 0
    for k in range(TRIALS):
        rng = np.random.default_rng(zlib.crc32(f"bluetooth_le/{snr}/{k}".encode()))
        v, d, lvl, _ = run_stages("bluetooth_le", sy.case(rng, snr))
        nv += int(v is not None and v.verified)
        nc += int(lvl == Level.CONFIRMED)
    return nv / TRIALS, nc / TRIALS


@pytest.mark.slow
def test_verification_is_monotonic_in_snr_3_to_12_db():
    """1 dB steps: never more than 2 of 20 fewer verified than at the step below, and >= 90 % from 5 dB."""
    curve = {s: _verified_fraction(s) for s in SNRS}
    v = [curve[s][0] for s in SNRS]
    drops = [(SNRS[i], v[i - 1], v[i]) for i in range(1, len(v)) if v[i] < v[i - 1] - 2 / TRIALS]
    assert not drops, f"verified fraction drops with rising SNR: {drops}; curve {curve}"
    assert all(curve[s][0] >= 0.9 for s in SNRS if s >= 5), curve


def test_hysteresis_keeps_a_packet_whole_that_one_line_cuts():
    """A burst hovering between the two lines with a few peaks above the high one is one segment; noise alone, with a
    floor + 8 dB line it never crosses, is the whole record."""
    fs = 8e6
    rng = np.random.default_rng(1)
    p = np.ones(80_000, dtype=np.float32)
    p[20_000:21_000] = 4.0                       # +6 dB: under the high line, over the low one
    p[20_300:20_360] = 12.0                       # two peaks above +8 dB (together > 0.1 % of the record, as on air)
    p[20_700:20_760] = 12.0
    st, en, cnt = find_segments_hysteresis(p * rng.uniform(0.95, 1.05, p.size).astype(np.float32), fs, 1e-6, 40e-6,
                                           high_db=8.0, low_db=3.0, gap_s=2e-6, power=True)
    assert int(cnt) == 1 and abs(int(st[0]) - 20_000) < 16 and abs(int(en[0]) - 21_000) < 16
    st, en, cnt = find_segments_hysteresis(np.ones(80_000, dtype=np.float32), fs, 1e-6, 40e-6, power=True)
    assert int(cnt) == 1 and int(st[0]) == 0 and int(en[0]) == 80_000


def _search_loop(fe):
    """The single-row search before phase 8F1 (find_sync per preamble, then the 80-symbol dedupe in a loop): the
    reference search_rows' vectorised rule is checked against."""
    from nacw.core.backend import to_host, xp_of
    from nacw.core.ble import adv_phy as A
    from nacw.core.dsp.fsk import find_sync, n_windows, phases_soft
    soft = phases_soft(fe.f, A.SPS)
    hits = []
    for pat in A.SYNC_BANK:
        for h in find_sync(soft > 0, pat, A.SYNC_MAX_ERR, A.SPS, fe.start, fe.end, min_sep_sym=80):
            if all(abs(h["sample"] - o["sample"]) >= 80 * A.SPS for o in hits):
                hits.append(h)
    hits.sort(key=lambda h: h["sample"])
    if hits:
        xp = xp_of(soft)
        ph = xp.asarray(np.array([h["phase"] for h in hits]))
        sy = xp.asarray(np.array([h["sym"] for h in hits]))
        idx = sy[:, None] + xp.arange(8, 40)[None, :]
        vals = to_host(xp.abs(soft[ph[:, None], xp.minimum(idx, soft.shape[1] - 1)]).mean(axis=1))
        for h, v in zip(hits, vals):
            h["dev_hz"] = float(v)
    return hits, n_windows(fe.start, fe.end, A.SPS, A.SPS, len(A.SYNC_BITS))


@pytest.mark.parametrize("seed", range(6))
def test_search_rows_keeps_the_hits_the_loop_kept(seed):
    """Phase 8F1: search_rows' vectorised one-hit-per-packet rule (chain_heads over find_sync's groups, then across the
    two preambles) against the single-row loop, on dense trains of both preambles at random spacings (chains of hits
    closer than 80 symbols, both patterns interleaved), several rows at once, each row with its own bursts."""
    from nacw.core.ble import adv_phy as A
    from nacw.core.dsp.fsk import FskFront
    rng = np.random.default_rng(seed)
    fronts = []
    for _ in range(3):
        n_sym = 6000
        sym = rng.choice([-1.0, 1.0], n_sym)
        t = 10
        while t < n_sym - 60:
            pat = A.SYNC_BANK[int(rng.random() < 0.3)].astype(float) * 2 - 1
            e = pat.copy()
            e[rng.choice(40, int(rng.integers(0, 4)), replace=False)] *= -1          # 0-3 errors: some miss
            sym[t: t + 40] = e
            t += int(rng.integers(20, 140))
        f = np.repeat(sym * 250e3, A.SPS).astype(np.float32) + rng.normal(0, 5e3, n_sym * A.SPS).astype(np.float32)
        f[rng.random(f.size) < 0.002] *= -1                                         # stray sample flips: neighbouring phases
        cut = np.sort(rng.choice(np.arange(1000, f.size - 1000), 4, replace=False))
        start, end = np.array([0, cut[1]], dtype=np.int64), np.array([cut[0], cut[3]], dtype=np.int64)
        fronts.append(FskFront(None, A.FS, f, start, end, 0.0, np.zeros(2), False))
    F = np.stack([fe.f for fe in fronts])
    got = A.search_rows(F, fronts)
    for fe, (hits, n_win) in zip(fronts, got):
        ref, n_ref = _search_loop(fe)
        assert n_win == n_ref and len(ref) >= 5
        assert [tuple(sorted(h.items())) for h in hits] == [tuple(sorted(h.items())) for h in ref]
