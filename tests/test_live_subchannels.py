"""Splitting wide detections into sub-channels (pipeline.subchannels) on synthetic composites: narrowband carriers in
one wide box are found on their raster; one wide OFDM signal is not cut into a comb of false channels."""
from __future__ import annotations

import numpy as np
import pytest

from nacw.core.capture import SnippetSource
from nacw.core.library import DEFAULT_LIBRARY, load_library
from nacw.pipeline.subchannels import records_over, split_box
from nacw.synth import modulators as sm


@pytest.fixture(scope="module")
def lib():
    return load_library(None, str(DEFAULT_LIBRARY))


def _noise(rng, n, p=1.0):
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * np.sqrt(p / 2)).astype(np.complex64)


def test_three_narrowband_carriers_in_one_wide_box(lib):
    rng = np.random.default_rng(1)
    fs, fc, dur = 3.125e6, 852.0e6, 0.1
    n = int(fs * dur)
    t = np.arange(n) / fs
    x = _noise(rng, n, 1e-3)
    chans = [851.5125e6, 852.0125e6, 852.6375e6]
    for c in chans:                                    # C4FM-like 4-level FSK at 4800 sym/s, 12.5 kHz channels
        y = sm.cpm(sm.fsk_bits(int(dur * 4800) + 8, 4, rng), 4800.0, fs, 0.75, None, 4)[:n]
        x[: len(y)] += y * np.exp(2j * np.pi * (c - fc) * t[: len(y)]).astype(np.complex64)
    src = SnippetSource(x, fs, fc)
    assert any(r["id"] == "lmr_800_trunked" for r in records_over(lib, 851.3e6, 852.8e6))
    kids, summ = split_box(src, 851.3e6, 852.8e6, 0.0, None, lib)
    centres = sorted(0.5 * (k["f_lo"] + k["f_hi"]) for k in kids)
    assert len(kids) == 3 and summ["one_signal"] is False, (kids, summ)
    assert all(abs(a - b) < 1.0 for a, b in zip(centres, chans))                     # on the 12.5 kHz raster
    assert all(k["method"].startswith("raster:") and 10e3 <= k["f_hi"] - k["f_lo"] <= 15e3 for k in kids)
    assert all(k["dur"] > 0.08 for k in kids)                                         # on for the whole window


def test_one_wide_ofdm_signal_is_not_split(lib):
    rng = np.random.default_rng(2)
    fs, fc, dur = 25e6, 2437e6, 0.02
    n = int(fs * dur)
    x = sm.ofdm(fs, 312.5e3, 0.8e-6, 52, dur, rng=rng)[:n] * 10.0 + _noise(rng, n, 1e-2)
    src = SnippetSource(x.astype(np.complex64), fs, fc)
    kids, summ = split_box(src, 2427e6, 2447e6, 0.0, None, lib)
    assert kids == [] and summ["one_signal"] is True, (kids, summ)


def test_lte_like_carrier_is_not_split(lib):
    rng = np.random.default_rng(3)
    fs, fc, dur = 15.36e6, 739e6, 0.02
    n = int(fs * dur)
    x = sm.ofdm(fs, 15e3, 4.7e-6, 600, dur, rng=rng)[:n] * 10.0 + _noise(rng, n, 1e-2)
    kids, summ = split_box(SnippetSource(x.astype(np.complex64), fs, fc), 734.5e6, 743.5e6, 0.0, None, lib)
    assert kids == [], (kids, summ)


def test_blind_split_by_valleys_and_times(lib):
    """Two bursts at frequencies no record's raster covers: cut blind, each with its own on-time."""
    rng = np.random.default_rng(4)
    fs, fc, dur = 2e6, 1350e6, 0.1                     # L-band radar allocation: no narrow raster there
    n = int(fs * dur)
    t = np.arange(n) / fs
    x = _noise(rng, n, 1e-3)
    a = sm.psk(fs, 50e3, int(0.04 * 50e3), 4, rng=rng)
    x[: len(a)] += a * np.exp(2j * np.pi * -300e3 * t[: len(a)]).astype(np.complex64)
    b = sm.psk(fs, 50e3, int(0.03 * 50e3), 4, rng=rng)
    k0 = int(0.06 * fs)
    x[k0: k0 + len(b)] += b * np.exp(2j * np.pi * 350e3 * t[k0: k0 + len(b)]).astype(np.complex64)
    kids, summ = split_box(SnippetSource(x, fs, fc), 1349.4e6, 1350.6e6, 0.0, None, lib)
    assert len(kids) == 2 and all(k["method"] == "blind" for k in kids), (kids, summ)
    kids.sort(key=lambda k: k["f_lo"])
    assert kids[0]["f_lo"] < 1349.7e6 < kids[0]["f_hi"] and kids[1]["f_lo"] < 1350.35e6 < kids[1]["f_hi"]
    assert kids[0]["t0"] < 0.01 and 0.03 < kids[0]["dur"] < 0.05                     # on / off times per child
    assert 0.055 < kids[1]["t0"] < 0.065 and 0.02 < kids[1]["dur"] < 0.04
